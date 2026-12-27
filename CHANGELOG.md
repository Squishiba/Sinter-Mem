# Changelog

All notable changes to **Sinter (`sinter-memory`)** are documented in this file.

## v0.4.3 — Seamless Native Lifecycle Hooks for Antigravity & OAuth Claude Code (`sinter-hook`)

### Pure-Stdlib Lifecycle Hook Bridge (`hook_cli.py`, `gateway.py`)
- Added **`POST /api/recall`** on `SinterGateway`: runs the warm local CPU semantic router + project/model scoping + skill hysteresis in ~10–15 ms and logs every hook turn to the live Win98 `Activity` feed.
- Added **`sinter-hook`** (`universal_attn_memory/hook_cli.py`): zero-torch pure-stdlib hook CLI (~30–40 ms total round-trip, fails open to `{}` if gateway is offline):
  - **`sinter-hook antigravity`**: Antigravity `PreInvocation` hook (`~/.gemini/config/hooks.json`) — automatically debounced on `invocationNum == 0`, returns `{}` on idle turns (`0` extra tokens), and injects `<sinter_memory>` + native `metadata.user_markdown` inline badge on active matches with **zero tool calls for recall**.
  - **`sinter-hook claude-code`**: Claude Code `UserPromptSubmit` hook (`~/.claude/settings.json`) — enables seamless auto-recall even on OAuth / Claude Max plans without overriding `ANTHROPIC_BASE_URL`.
- Added explicit opt-in **Antigravity** (`hooks.json` + `mcp_config.json --write-only`) and **Claude Code hook** support to `sinter setup` and `sinter connect antigravity`.

## v0.4.2 — Strict Gating for Pinned Memories & Quiet Multi-Step Tool Loops

### Bug Fixes (`semantic_router.py`, `proxy.py`)
- **Fixed `pinned=True` over-firing:** Pinning a memory now strictly protects it from retention fade, pruning, and auto-quarantine without forcing it into unrelated prompts (keeping idle turns at `0` extra tokens and preventing Thinking notice spam). True unconditional system-prefix rules remain available via explicit `metadata={"always_on": True}` (tracked separately in `X-Sinter-Always-On`).
- **Quiet multi-step agent tool loops:** Automatically skips dynamic re-gating and Thinking notices on mid-loop tool-result continuations (`role="tool"`, Anthropic `tool_result`-only turns, OpenAI Responses `function_call_output`), emitting `X-Sinter-Skipped: tool_continuation`.

## v0.4.1 — Collapsible Thinking Notices, Live Activity Feed & `sinter watch`

### Live In-Chat Visibility (`gateway.py`, `proxy.py`)
- Added **`response_notice`** (`"thinking"` default, `"thinking_always"`, `"footer"`, `"off"`) in `sinter.toml` and live via `POST /api/activity/config`:
  - **OpenAI Chat Completions (`/v1/chat/completions`, JSON & SSE):** injects `[Sinter] used <IDs> (<project> · <ms>)` directly into the collapsible **`reasoning_content` (Thinking)** block so chat harnesses (OpenCode, Paseo, Open WebUI) display memory activity inside Thinking without touching the assistant's reply text.
  - **Anthropic (`/v1/messages`) & OpenAI Responses (`/v1/responses`):** safely falls back to a subtle 1-line inline footer (skipped automatically on tool-call turns) so Anthropic's cryptographic `thinking` signatures are never broken.
  - Added **`strip_sinter_notices`** in `proxy.py` to strip previous Sinter footers from assistant history before forwarding upstream so the model never sees or mimics them.
- Silent on idle turns by default (`thinking_always` reports `idle · 0 extra tokens` when verifying setup).

### Live Gateway Activity Feed & `sinter watch` (`gateway.py`, `demo/index.html`, `cli.py`)
- Added thread-safe **`ActivityFeed`** ring buffer + SSE pub/sub (`GET /api/activity`, `GET /api/activity/stream`, `POST /api/activity/config`) with multi-user vault isolation.
- Added a collapsible **Live Gateway Activity** drawer + live `Chat Notice` selector right inside the Windows 98 UI status bar (hidden in standalone non-gateway mode, pulses green on memory fire, auto-refreshes `fire_count`).
- Added **`sinter watch`** CLI subcommand for live terminal activity streaming.

## v0.4.0 — Unified Gateway, Thin MCP Server & Hosted-Model Support

### Unified Gateway & `sinter` CLI (`gateway.py`, `cli.py`)
- Added **`SinterGateway`** (`sinter serve --config sinter.toml`): runs the embedded **Windows 98 UI** (`/` & `/api/*`), aggregated `/v1/models`, and multi-backend OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`), Anthropic (`/v1/messages`), and Google Gemini passthrough on **one single port** backed by one shared `sinter.db` or encrypted `--vault-dir`.
- Added **automatic per-backend capability negotiation** (plus per-backend `default_headers`, transparent vendor header forwarding, and automatic skip for internal harness title-generator calls): local backends with compiled artifacts seamlessly inject `vllm_xargs.attn_memory` (`0` extra tokens), while uncompiled local servers and hosted APIs automatically use the local CPU semantic gate + cache-safe tail injection.
- Added **header-free URL path routing** (`/p/<project>/v1/...` and `/b/<backend>/v1/...`), **`sinter env`** (`sh`/`fish`/`powershell` exports for any CLI/SDK), and **`sinter wrap <cmd>`** (auto-scopes CLI harnesses to the current git repo with zero config edits).
- Added guided **`sinter setup`** with explicit `"Allow Sinter to ...?"` opt-in prompts, automatic `.bak` backups, and **Transparent mode** auto-detectors for **OpenCode**, **Claude Code** (`~/.claude/settings.json`), **Codex CLI** (`~/.codex/config.toml`), and **Continue** (`~/.continue/config.json`) — zero duplicate model entries — alongside `sinter init`, `sinter serve`, `sinter mcp`, and `sinter connect`.

### Thin Stdio MCP Server (`mcp_server.py`, `sinter-mcp`)
- Added zero-dependency JSON-RPC 2.0 stdio **`SinterMCPServer`** (`sinter-mcp` / `sinter mcp`) for OAuth-locked harnesses that cannot override model `baseURL` (Claude Desktop, Antigravity, etc.), exposing `sinter_recall`, `sinter_remember`, `sinter_tune`, `sinter_forget`, and `sinter_list` over the exact same `sinter.db` / encrypted vault and CPU semantic gate, plus **`--write-only`** mode when paired with the transparent Gateway so models never double-recall.
- Added `tests/test_gateway_and_mcp.py` verifying `sinter.toml`, unified multi-backend auto-negotiation, OpenAI `/v1/responses` + title-skip, header-free URL routing, shared encrypted vaults, explicit-consent `sinter setup`, and JSON-RPC stdio MCP (full & `--write-only`) end-to-end.

### Model-Agnostic Local CPU Semantic Sidecar Router (`universal_attn_memory/semantic_router.py`)
- Added **`SemanticSidecarRouter`** with pluggable `TextEmbedder` backends:
  - **`HuggingFaceCPUEmbedder`**: runs tiny local CPU embedding models (e.g. `sentence-transformers/all-MiniLM-L6-v2`, ~5–12 ms/turn, LRU-cached, zero `sentence-transformers` package required).
  - **`HashNgramEmbedder`**: zero-ML pure-NumPy deterministic fallback (`<0.2 ms/turn`) when no embedding weights are installed.
  - **`CallableEmbedder`**: wraps any custom embedder (Ollama, ONNX Runtime, etc.).
- Preserves Sinter's core gating invariants without needing LLM weights: **Variant B sibling-free compilation (`0.0` drift)**, contrastive near-miss suppression, hybrid exact-identifier lexical boost (`STM32H743`, IDs, `/aliases`), two-way user self-tuning (`custom_threshold`), and **Schmitt-trigger multi-turn skill hysteresis**.

### Cache-Safe Tail Injection & Anthropic `/v1/messages` Proxy (`universal_attn_memory/proxy.py`)
- Added **`--hosted`** preset plus `--router {keyword,semantic}`, `--embed-model`, `--embed-local-only`, `--injection-mode {system,cache_safe}`, and `--upstream-api-key-env` to `sinter-proxy`.
- Added **`cache_safe` injection mode**: keeps **Pinned** memories in the stable sorted system prefix and appends dynamic per-turn memories/skills as `<sinter_memory>...</sinter_memory>` on the latest user turn (preserving both plain strings and multimodal content block arrays) so Anthropic/OpenAI/Gemini prefix prompt caches stay **100% cache-hot** and idle turns add **0 tokens**.
- Added native **Anthropic `/v1/messages`** proxying (JSON + SSE streaming, `x-api-key` / `anthropic-version` / `anthropic-beta` header forwarding, `cache_control` system block preservation, and `X-Sinter-Token` precedence in multi-user vault mode so vault tokens never leak to third-party APIs).
- Added `tests/test_semantic_router.py` covering sibling-free isolation, self-tuning, hysteresis, cache-safe OpenAI + Anthropic JSON/SSE proxying, multi-user vault no-leak, and live CPU `all-MiniLM-L6-v2` paraphrase verification.

## v0.3.0 — Multi-User Per-User Encrypted Vaults

### Encrypted Per-User Vaults & Isolation (`universal_attn_memory/vault.py`, `vault_cli.py`)
- Added **`VaultCrypto`**: industry-standard `AES-256-GCM` (`cryptography.hazmat.primitives.ciphers.aead.AESGCM`, optional extra `sinter-memory[crypto]`) with per-vault salted `hashlib.scrypt` key derivation, fresh 96-bit nonces, per-field AAD binding, and `zeroize()` key wiping on lock.
- Added **`EncryptedLessonStore`**: wraps `SQLiteLessonStore(..., enable_fts=False)` so **0 plaintext bytes** of memory rules, triggers, origins, or `SKILL.md` bodies ever touch disk or SQLite FTS shadow tables; transparently decrypts on read/search and supports atomic `reencrypt_in_place`.
- Added **`MultiUserVaultManager`** & **`sinter-vault` CLI**: physically isolated per-user `vaults/users/<user_id>/sinter.db` + encrypted `snapshots/` (`0700`/`0600`), `scrypt`-hashed token registry (`users.json`, raw tokens never persisted), `create-user`, `list-users`, `disable-user`/`enable-user`, atomic `rotate-token` re-encryption, optional read-only `shared` team vault, and automatic idle session eviction + key zeroization.
- Added optional `crypto` encryption support to `UnifiedStateSnapshot.save`/`load` and `InvisibleWarmupManager`.

### Multi-User Proxy & Windows 98 Logon UI (`proxy.py`, `ui_cli.py`, `demo/`)
- Added `--vault-dir`, `--require-auth`, and `--idle-timeout-s` to `sinter-proxy` (standard `Authorization: Bearer <token>` routing, `401` on missing/invalid/disabled tokens, `X-Sinter-User` header, zero cross-user leakage; single-user mode 100% unchanged).
- Added `--vault-dir` and classic **Windows 98 Vault Logon** dialog + `Lock` button (`sessionStorage`-only token handling) to `sinter-ui` / `demo/` (hidden automatically in single-user mode).
- Added plain-English **Walkthrough 6** in `docs/user_guide.md` and `tests/test_vault.py` (17/17 test suites).

## v0.2.0 — Unified State-Snapshot, Tri-Mode Skills, Self-Tuning & Windows 98 Classic UI

### Zero-Gradient Unified State-Snapshot & Invisible Load-Time Auto-Warmup (`state_snapshot.py`, `verify_cli.py`)
- Added **Unified State-Snapshot** (`UnifiedStateSnapshot`, `UnifiedStateSnapshotEngine`): captures native Attention KV + Mamba-2/SSM recurrent states (`a_bar` cumulative decay) in a single zero-gradient forward pass (~30–400 ms/memory, compatible with quantized models).
- Enforced stress-tested production invariants: **Ephemeral Clean-Branch** injection (0 multi-turn spillover), **Single-System-Block Delimiter Stripping** (`detect_system_delimiters` across Llama, Gemma, Mistral, Qwen, Nemotron, plus fallback) with exact positive RoPE shifts `delta = T_cur - start >= 0`, **Associative SSM State Monoid** (`S_out = a_bar * S_base + S_mem`), and optional FP16 truncated-SVD compression (`compress_ssm_svd`, 5.5× smaller Mamba-2 states).
- Added **`InvisibleWarmupManager`** + `ModelFingerprint` (`compute_model_fingerprint`, `fingerprint_from_model_name`): non-blocking background warmup on model load prioritized by `pinned` and `fire_count`, warm disk reuse keyed by `(model_fingerprint, content_sha256)`, and targeted re-capture on edits.
- Added **`sinter-verify` CLI** (`verify_cli.py`): runs the 7-test (or `--quick` 4-test) Unified State-Snapshot compatibility battery against any HuggingFace causal, multimodal, sliding-window, or Mamba-2 hybrid model.

### Model-Scoped Memories (`store.py`, `lifecycle.py`, `engine.py`, `proxy.py`)
- Added `model_scope` (`"all"` default vs. specific model ID/fingerprint) across `StoredLesson`, idempotent SQLite migration, `JsonlLessonStore`, `MemoryLifecycleManager.set_model_scope`, `SinterEngine.prepare_turn`, and `SinterOpenAIProxy` (`X-Sinter-Model` auto-detection & filtering).

### Tri-Mode Skills (`universal_attn_memory/skills.py`)
- Added `memory_type = "skill"` alongside `"behavior"` and `"exact_fact"`, with pure-stdlib `SKILL.md` YAML-frontmatter parser/serializer (`parse_skill_md`, `dump_skill_md`, `load_skills_dir` — zero PyYAML dependency).
- Added `SkillRouter` with empirically validated sibling-free MIL gating (`fit_skill_gate_row`), **Three-Zone Routing** (`full` body / `maybe` 1-line hint / `0`-token `off`), `SKILL_SENSITIVITY_PRESETS` (`strict` `0.55/0.35`, `balanced` `0.42/0.28`, `lenient` `0.35/0.22`), explicit `/skill-name` escape hatch, **Top-`K` + token budget caps**, project scoping, **Schmitt-trigger multi-turn hysteresis**, and zero-GPU `route_text` fallback.
- Added domain-aware Leave-One-Out install Gate Health Check (`check_skill_gate_health`, `SkillHealthReport`).

### Two-Way User Self-Tuning (`lifecycle.py`, `store.py`, `engine.py`, `proxy.py`)
- Added `record_miss(...)` (symmetric mirror of `record_pushback` with anchored positive BCE boost & `0.0` sibling drift) and `reset_tuning(...)` in `MemoryLifecycleManager`, persisted via idempotent SQLite migration (`miss_count`, `custom_threshold`).
- Wired `SkillRouter` into `SinterEngine` (`add_skill`, `prepare_turn`) and `SinterOpenAIProxy` (`X-Sinter-Session`, `X-Sinter-Skill-Sensitivity`, `X-Sinter-Active-Skills`, `X-Sinter-Maybe-Skills`).

### Windows 98 Classic Browser UI (`sinter-ui` / `demo/`)
- Reskinned `demo/index.html` into a spacious, decluttered **Windows 98 Classic UI** (`14–15px` typography, calm 4-item toolbar with collapsible `Filters & Tools`, compact single-line Explorer rows, empty-state inspector until selected).
- Added **`Skills`** type filter, `SKILL` badges, **`+ Skill`** (`SKILL.md` paste/import) & **`Export SKILL.md`**, **`Sensitivity: Strict | Balanced | Lenient`**, one-click **`Fire Less` / `Fire More` / `Reset`** self-tuning, and **`Applies to: All Models | This Model Only`** scoping.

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
