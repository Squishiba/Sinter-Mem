# Sinter User Guide — Step-by-Step Real-World Walkthroughs

This guide walks through every common Sinter workflow in plain English, using concrete examples you can copy and run right away.

> **New to Sinter?** Start with **Walkthrough 1** (takes ~3 minutes and works with Ollama, vLLM, SGLang, or `llama-server` without touching model weights).

---

## Walkthrough 1: Your Everyday Setup (Browser Manager + Any Local LLM)

**Goal:** Manage all your AI rules, facts, and skills in a simple browser window (`sinter-ui`) while your local chat app (Open WebUI, OpenCode, Continue, or `curl`) automatically receives *only* the memories that apply to each message — with `0` extra tokens on unrelated chats.

### Step 1 — Install Sinter

```bash
git clone https://github.com/Squishiba/Sinter-Mem.git
cd Sinter-Mem
pip install -e .
```

### Step 2 — Open the Memory Manager (`sinter-ui`)

Start the Windows 98 Classic browser app backed by a local `sinter.db` file:

```bash
sinter-ui --db sinter.db --port 8765
```

Open `http://127.0.0.1:8765` in your browser. It opens straight onto the **Memory DB** tab in calm **Simple** mode.

Try adding two real-world memories:
1. Click **`+ Add`**, leave Type as **Behavior (Rule)**, leave Applies to as **All Models**, and enter:
   * **ID:** `bash-strict`
   * **Rule:** `Whenever writing a Bash script, always start it with #!/usr/bin/env bash and put set -euo pipefail on the next line.`
   * Click **Save**.
2. Click **`+ Add`** again, switch Type to **Exact Fact**, and enter:
   * **ID:** `home-nas`
   * **Rule:** `My home NAS server is at IP 198.51.100.42 on port 9443.`
   * Click **Save** (and click **★ Pin** if you never want this fact to fade).

### Step 3 — Start the Drop-In Proxy (`sinter-proxy`)

In a second terminal, point `sinter-proxy` at your running LLM server and the **exact same `sinter.db`** file (SQLite WAL mode lets both run safely side by side):

```bash
# If you run Ollama (default port 11434):
sinter-proxy --upstream http://127.0.0.1:11434 --db sinter.db --port 8770 --fallback-prompt-inject

# If you run vLLM or SGLang (default port 8000):
sinter-proxy --upstream http://127.0.0.1:8000 --db sinter.db --port 8770 --fallback-prompt-inject

# If you run llama.cpp llama-server (default port 8080):
sinter-proxy --upstream http://127.0.0.1:8080 --db sinter.db --port 8770 --fallback-prompt-inject
```

> **Tip:** `--fallback-prompt-inject` tells the proxy to inject matching standing rules automatically even before you have compiled binary artifacts for that model. Unrelated prompts still receive **`0` extra tokens**.

### Step 4 — Point Your Chat App at the Proxy & Verify

In Open WebUI, OpenCode, Continue, or any OpenAI-compatible client, set:
* **Base URL:** `http://127.0.0.1:8770/v1`
* **API Key:** anything non-empty (e.g., `local`)

Test it with two `curl -i` calls and watch the `X-Sinter-*` response headers:

```bash
# 1) Unrelated prompt -> ZERO memories fire (0 extra tokens!)
curl -i -s http://127.0.0.1:8770/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"your-model-name","messages":[{"role":"user","content":"What is 2 + 2?"}]}'
# Look for:
#   X-Sinter-Active-Behaviors:
#   X-Sinter-Active-Facts:

# 2) Matching prompt -> ONLY home-nas & bash-strict fire!
curl -i -s http://127.0.0.1:8770/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"your-model-name","messages":[{"role":"user","content":"Write a Bash script to ping my home NAS"}]}'
# Look for:
#   X-Sinter-Active-Behaviors: bash-strict
#   X-Sinter-Active-Facts: home-nas
```

Whenever you add, edit, archive, or pin a memory in the browser at `http://127.0.0.1:8765`, the proxy picks it up immediately on the very next message — no restart required.

---

## Walkthrough 2: Writing, Importing, and Tuning a `SKILL.md` Playbook

**Scenario:** You have a multi-step deployment checklist (with exact CLI flags) that you only want loaded when you're actually working on Docker deploys — never wasting 250 tokens on everyday chats.

### Step 1 — Create a `SKILL.md` File

Save a file named `skills/docker-deploy/SKILL.md` with YAML frontmatter at the top and your full instructions below:

```markdown
---
id: docker-deploy
name: Safe Offline Docker Runner
description: Use when writing docker run commands for isolated GPU containers.
project_id: global
triggers:
  - "docker run GPU container offline"
  - "launch non-root docker command for testing"
  - "isolated docker flags for GPU test"
near_misses:
  - "how do Linux cgroups work in theory"
  - "compare Docker and Podman architectures"
explicit_aliases:
  - "docker"
  - "gpu-docker"
---
When generating any `docker run` command in this workspace, ALWAYS include:
1. `--user "$(id -u):$(id -g)"` so created files stay owned by the host user.
2. `--network none` for offline test runs.
3. `--rm` so stopped test containers do not pile up.
4. Put the final runnable command in a single `bash` code block.
```

**What each field does:**
* `triggers`: 2–4 short example requests where this skill **should** activate.
* `near_misses`: 1–3 similar-sounding topics where it should **stay off** (prevents false alarms!).
* `explicit_aliases`: Slash shortcuts so you can always force-invoke it manually by typing `/docker` or `/docker-deploy` in your prompt.

### Step 2 — Import It (Browser UI or Python)

* **Browser UI (easiest):** Open `http://127.0.0.1:8765`, click **`+ Add`** → switch to the **`Paste SKILL.md`** tab → paste the file above → click **`Import SKILL.md`**.
* **Python folder loader:**
  ```python
  import sinter
  skills = sinter.load_skills_dir("./skills")  # finds all **/SKILL.md and **/*.skill.md
  ```

### Step 3 — Tune How Often It Fires (No Math Required)

* **Global sensitivity:** In the browser UI, click **`Filters & Tools`** and pick **`Strict`**, **`Balanced`** (default), or **`Lenient`**.
  * Over HTTP proxy, you can also pass `X-Sinter-Skill-Sensitivity: lenient` (or `strict` / `balanced`) and `X-Sinter-Session: my-chat-1` so multi-turn follow-ups (*"now add a volume mount"*) keep the active skill latched until you switch topics.
* **Per-skill two-way self-tuning:** Click any skill (or memory) in the Memory DB and use the **Firing Tuning** buttons:
  * Fired when it shouldn't have? Click **`Fire Less`** (nudges *only* that skill's threshold up — zero effect on other skills).
  * Missed a prompt where you wanted it? Click **`Fire More`**.
  * Want to start fresh? Click **`Reset`**.

---

## Walkthrough 3: Projects, Smart Fade, and Model-Specific Memories

**Scenario:** You work on a `rust-api` project and a `home-lab` project, and you also have one formatting fix that only `Model-A` needs (not `Model-B`).

### Keeping Projects Separate
1. In the browser UI (`http://127.0.0.1:8765`), click **`Filters & Tools`** → **`+ Project`** → create `rust-api`.
2. Choose its fade rule:
   * **`Fade Unused`** (default): memories that never get used gently fade based on **active turns in `rust-api`** — if you take a 3-week vacation from `rust-api`, the clock freezes automatically so nothing disappears while you're away! Memories that fire regularly grow stronger automatically, and faded ones are *archived* (never deleted — one-click **`Restore (Undo)`** brings them right back).
   * **`Keep Forever`**: turns off automatic fading for that project.
3. Tag a memory with `rust-api` (or leave it `Global` to apply everywhere).
4. When calling `sinter-proxy`, send the header `X-Sinter-Project: rust-api` (or launch with `--default-project rust-api`). Only `Global` + `rust-api` memories will be eligible; `home-lab` memories will never bleed in.

### Marking a Memory for One Specific Model Only
Some lessons are really workarounds for a quirk in one specific model.
* In the browser UI Inspector, set **`Applies to`** to **`This Model Only (<active-model>)`** instead of **`All Models`**.
* Those rows show a compact `Model-only` tag in the list.
* When you switch to a different model (via `X-Sinter-Model: <model-id>`, `body["model"]`, or `engine.set_model_fingerprint(...)`), Sinter automatically hides memories scoped to other models while keeping all **`All Models`** memories active.

---

## Walkthrough 4: Testing Any New Model You Download (`sinter-verify`)

Before trusting Sinter's zero-gradient **Unified State-Snapshot** on a brand-new model you just downloaded (Transformers, Sliding-Window models like Gemma 4, or Mamba-2 hybrids like Nemotron), run the built-in self-check:

```bash
# Quick 4-test check (~5–20 seconds on GPU)
sinter-verify --model /path/to/your-model --quick --local-files-only

# Full 7-test stress suite + JSON report (~1–2 minutes on GPU)
sinter-verify --model /path/to/your-model --out verify_report.json --local-files-only
```

*(Omit `--local-files-only` if passing a HuggingFace Hub repo ID like `mistralai/Ministral-3-3B-Instruct-2512`.)*

### What Each Test Checks
| Test | Included in `--quick`? | What It Verifies |
| --- | :---: | --- |
| **`T0`** | Yes | Single State-Snapshot matches a real system prompt (`[SINTER_OK]`). |
| **`T1`** | Yes | **Long-context needle preservation:** puts `QUARTZ-7741` in Turn 1 + multi-turn filler, then injects 2 memories at the current turn boundary with `0` re-prefill — checks that the model remembers Turn 1 *and* follows both injected memories. |
| **`T2`** | Full | **4-memory heavy stack** in both forward and reverse order (catches duplicate-header confusion or Mamba decay). |
| **`T3`** | Yes | **Clean-branch isolation:** confirms firing a memory on one turn does not leak (`off_clean=True`) into an unrelated branch. |
| **`T4`** | Full | **Long (~215-token) skill retention** (5-step checklist ending with `RELEASE_GATE_GREEN`). |
| **`T5`** | Full | **Unicode, JSON, angle brackets, and braces** (`{"tag":"<ok|α>","sym":"λ→Ω"}`). |
| **`T6`** | Yes | **Explicit user override:** confirms the model obeys when the user explicitly tells it to ignore an active rule. |

**Troubleshooting tips:**
* **Reasoning / `<think>` models cutting off mid-thought?** Pass `--max-new-tokens 320`.
* **Running out of VRAM on a large model?** Pass `--dtype fp16` or `--device auto`.
* **A model fails `T1` or `T2`?** You can still use that model safely with Sinter's `sinter-proxy --fallback-prompt-inject` gated text path — your `sinter.db` memories never change.

---

## Walkthrough 5: Zero-Gradient Python Integration (Invisible Load-Time Warmup)

Want to see **Unified State-Snapshot + `InvisibleWarmupManager` + Model Scope + Clean-Branch Stacking** run end-to-end on CPU in 1 second with zero downloads?

```bash
python3 examples/04_state_snapshot_warmup.py
```

Here is the real-world pattern it demonstrates for any PyTorch / HuggingFace app:

```python
import sinter

# 1) Open your portable SQLite memory store (shared with sinter-ui & sinter-proxy)
store = sinter.SQLiteLessonStore("sinter.db")

# 2) Attach your loaded model — starts serving IMMEDIATELY while snapshots warm in the background
warmup = sinter.InvisibleWarmupManager(store, cache_dir=".sinter_cache")
warmup.attach_model(model, tokenizer, model_id="my-local-model")
#   - First time ever seeing this model: snapshots active memories once (~30–400 ms each, 0 gradients)
#   - Every future load: reloads straight from disk in <50 ms!
#   - Edit 1 memory later: ONLY that 1 memory re-snapshots (content_hash check)

# 3) On a turn where memories fire, inject onto an EPHEMERAL clean branch of your chat cache
snap_engine = sinter.UnifiedStateSnapshotEngine()
active_snaps = [s for lid in firing_ids if (s := warmup.get_snapshot(lid)) is not None]

# base_cache stays 100% untouched -> 0 multi-turn spillover when the next turn switches topics!
branch_cache = snap_engine.stack_onto_cache(base_cache, active_snaps, model)
```

---

## Walkthrough 6: Multi-User Encrypted Vaults (Sharing One Server Safely)

**Scenario:** Two or more people (or you + a teammate/household) share one GPU server running Sinter. Everyone wants their own private memories & skills encrypted at rest, with zero chance of Alice's personal facts leaking into Bob's chats — plus optional shared team rules.

### Step 1 — Install the Optional Encryption Extra

```bash
pip install -e ".[crypto]"
```

*(Installs `cryptography` for standard **AES-256-GCM** authenticated encryption paired with Python's built-in `scrypt` key derivation. Single-user mode continues to work with zero extra packages.)*

### Step 2 — Create Encrypted User Vaults (`sinter-vault`)

```bash
# Create Alice's and Bob's encrypted vaults (each prints a Bearer token ONCE — save it!)
sinter-vault --vault-dir ./vaults create-user alice --display-name "Alice" --admin
sinter-vault --vault-dir ./vaults create-user bob   --display-name "Bob"

# Optional: add a non-secret shared team rule everyone receives (read-only for regular users)
sinter-vault --vault-dir ./vaults add-shared \
  --id team-lint \
  --rule "Always format Python files with 4-space indentation and type hints."
```

Each user gets a physically separate `vaults/users/<user_id>/sinter.db` and encrypted `snapshots/` folder (`0700`/`0600` permissions). Raw Bearer tokens are **never** stored on disk — only salted `scrypt` hashes — and `0` bytes of plaintext memory content appear in `sinter.db` or cached `.pt` snapshots.

### Step 3 — Start the Multi-User Browser Manager & Proxy

```bash
# Terminal 1: Windows 98 Memory Manager with Logon Dialog
sinter-ui --vault-dir ./vaults --host 0.0.0.0 --port 8765

# Terminal 2: Multi-user OpenAI Proxy (requires each user's Bearer token)
sinter-proxy --upstream http://127.0.0.1:8000 --vault-dir ./vaults --host 0.0.0.0 --port 8770 --fallback-prompt-inject
```

### Step 4 — Connect From Each Person's Computer

* **Browser UI (`http://<server-ip>:8765`):** Shows a classic Windows 98 **Sinter Vault Logon** dialog. Paste your Bearer token (`sinter_alice_...`) to unlock your private vault. Click **`Lock`** (or close the tab) anytime to zeroize your key in RAM and lock the UI.
* **OpenCode / Open WebUI / Continue / `curl`:** Paste your personal Bearer token directly into the app's **API Key** field and set the Base URL to `http://<server-ip>:8770/v1`.
  * Missing or invalid tokens get `401 Unauthorized`.
  * Alice's token routes strictly to Alice's encrypted vault (`X-Sinter-User: alice`); Bob's routes strictly to Bob's (`X-Sinter-User: bob`).
  * Idle vaults automatically lock and zeroize their keys from RAM (`--idle-timeout-s 1800`).

### Rotating a Compromised Token or Disabling a User

```bash
# Re-encrypts Alice's DB + snapshots atomically under a brand-new token (old token immediately invalid)
sinter-vault --vault-dir ./vaults rotate-token alice --old-token sinter_alice_...

# Immediately lock out a user without deleting their vault
sinter-vault --vault-dir ./vaults disable-user bob
```

---

## Quick Cheat Sheet: Which Mode Should I Use?

| Your Setup | Recommended Sinter Path | Setup Effort |
| --- | --- | --- |
| **Ollama, vLLM, SGLang, `llama-server`, Open WebUI, OpenCode** | `sinter-ui --db sinter.db` + `sinter-proxy --upstream ... --db sinter.db --fallback-prompt-inject` | **2 commands** (no code!) |
| **PyTorch / HuggingFace app (Dense, Gemma 4 SWA, or Nemotron Mamba-2, incl. quantized)** | `InvisibleWarmupManager` + `UnifiedStateSnapshotEngine` (`0` gradients, `~30–400 ms`/memory) | **~10 lines of Python** |
| **Ultra-compact single-layer binary for `llama.cpp` / C99 (`~32–132 KiB`/memory)** | `calibrate_hf_model()` + `SinterEngine.export_sinter_bin()` + [`c/sinter_ggml.h`](../c/sinter_ggml.h) | See [`docs/llamacpp_integration.md`](llamacpp_integration.md) |
