# Sandrune Engineering Docs Hub — Apple Silicon Linux AI Inference (Asahi / Omarchy / Mesa Honeykrisp)

Canonical documentation, driver RFC patches, formal verification proofs, CLI/TUI control plane, and Omarchy desktop integration for **Sandrune** (`v0.5.0`) on Apple Silicon (`M1`–`M4`) Linux.

> **Agent-First Manifest:** See [`docs/sandrune/llms.txt`](llms.txt) for an `llmstxt.org`-formatted index of every Sandrune document, patch, script, and recipe.

---

## Quick-Lookup Table (Questions → Exact Files & Commands)

| Question | Exact File(s) | Exact Command / Env |
| :--- | :--- | :--- |
| **How do I enable AGX `0x6f` matrix cores?** | [`MESA-HONEYKRISP-COOPMAT-RFC.md`](MESA-HONEYKRISP-COOPMAT-RFC.md), [`mesa-honeykrisp-coopmat-rfc.patch`](patches/mesa-honeykrisp-coopmat-rfc.patch) | `HK_ENABLE_COOPMAT=1` + `VK_DRIVER_FILES=~/.local/opt/mesa-hk-coopmat/share/vulkan/icd.d/asahi_icd.aarch64.json`, or `sandrune bench --coopmat <model>` / `sandrune serve --coopmat ...` |
| **Where are the Z3, Model-Check, SymPy & Hypothesis proofs?** | [`tools/sandrune/verify_formal.py`](../../tools/sandrune/verify_formal.py) | `uv run --no-project --with z3-solver --with hypothesis --with sympy python3 tools/sandrune/verify_formal.py` |
| **How do I add Sandrune to Omarchy Waybar & Hyprland?** | [`waybar-sandrune.jsonc`](../../tools/sandrune/omarchy/waybar-sandrune.jsonc), [`waybar-sandrune.css`](../../tools/sandrune/omarchy/waybar-sandrune.css), [`hyprland-sandrune.conf`](../../tools/sandrune/omarchy/hyprland-sandrune.conf) | `sandrune waybar` (Waybar JSON), `Super+Shift+I` or click Waybar module to launch `sandrune-tui` |
| **How do I open the Sandrune terminal dashboard?** | [`tools/sandrune/sandrune-tui`](../../tools/sandrune/sandrune-tui) | `tools/sandrune/sandrune-tui` (interactive curses) or `tools/sandrune/sandrune-tui --once` (headless snapshot) |
| **How do I check Vulkan, UMA, cache & thermal health?** | [`tools/sandrune/sandrune`](../../tools/sandrune/sandrune) | `sandrune doctor --coopmat` |
| **How do I inventory local models & pick `--moe-k` / `--loop` / `--engram`?** | [`tools/sandrune/sandrune`](../../tools/sandrune/sandrune), [`recipes/README.md`](../../tools/sandrune/recipes/README.md) | `sandrune models` and `sandrune advise <model.gguf>` |
| **How do I serve a model safely inside 15–16 GiB UMA?** | [`tools/sandrune/sandrune`](../../tools/sandrune/sandrune), [`16gb-mac-coding-moe.toml`](../../tools/sandrune/recipes/16gb-mac-coding-moe.toml) | `sandrune serve <model.gguf> --alias <name> --coopmat --dry-run` (or `--start`) |
| **How do I benchmark Sandrune vs stock Vulkan + measure watts & BW%?** | [`tools/sandrune/sandrune`](../../tools/sandrune/sandrune) | `sandrune bench <model.gguf> --coopmat --compare-stock` |
| **How do I profile AGX registers, spills & GPU timestamps?** | [`tools/sandrune/sandrune`](../../tools/sandrune/sandrune) | `sandrune prof <model.gguf> --coopmat` (`SANDRUNE_PROF=1`) |
| **How do I accelerate `whisper.cpp` / `sd.cpp` with Sandrune?** | [`tools/sandrune/sandrune`](../../tools/sandrune/sandrune) | `sandrune preload [--coopmat] -- <command> [args...]` |
| **How do I package Sandrune on Arch / Omarchy ARM64?** | [`tools/sandrune/omarchy/PKGBUILD`](../../tools/sandrune/omarchy/PKGBUILD) | `makepkg -si` inside [`tools/sandrune/omarchy/`](../../tools/sandrune/omarchy) |
| **Where are the live M1 Pro benchmarks & Multi-Pass Audit receipts?** | [`MAC-PARITY-BLUEPRINT.md`](MAC-PARITY-BLUEPRINT.md) | See §7 (Phase 1–2), §8 (AGX `0x6f` + MoE `MUL_MAT_ID`), and §9 (`15,268/15,268` across 16 op families, 8/8 verification/fuzz checks, `end-to-end QA`, `code cleanup`) |
| **Where is the Sandrune C++/GLSL Vulkan backend source?** | [`ggml-vulkan.cpp`](../../ggml/src/ggml-vulkan/ggml-vulkan.cpp) | Repo root (`v0.5.0`) |

---

## Core Architecture & Engineering Documents

- **[Sandrune Master Blueprint (`MAC-PARITY-BLUEPRINT.md`)](MAC-PARITY-BLUEPRINT.md)** — Full Apple Silicon (`M1`–`M4`) hardware inventory, Tier 1–2 optimization levers, model compatibility matrix, phased roadmap, live M1 Pro receipts (`§7`–`§8`), and **§9 Formal Verification, `end-to-end QA`, `code cleanup` & Multi-Pass Audit Sign-Off**.
- **[Mesa Honeykrisp `VK_KHR_cooperative_matrix` RFC (`MESA-HONEYKRISP-COOPMAT-RFC.md`)](MESA-HONEYKRISP-COOPMAT-RFC.md)** — Exact AGX `0x6f` hardware matrix architecture, Z3-proven 32-lane → `8×8` bijection, 13-file (`+543/-5` lines) Mesa patch breakdown, local build instructions without touching `/usr` Mesa, upstream MR checklist, and `drm/asahi` `VK_EXT_external_memory_host` / Zero-Bounce UMA analysis.
- **[Mesa Honeykrisp `0x6f` Patch (`mesa-honeykrisp-coopmat-rfc.patch`)](patches/mesa-honeykrisp-coopmat-rfc.patch)** — Complete 13-file (`+543/-5` lines) patch against Mesa `main` (`a2ca0ac`) implementing `VK_KHR_cooperative_matrix` (`8×8×8` & `16×16×16` for `F16×F16+F16->F16`, `F16×F16+F32->F32`, `F32×F32+F32->F32`) behind `HK_ENABLE_COOPMAT=1`.

---

## CLI, TUI, Formal Verification & Omarchy Integration

- **[`tools/sandrune/sandrune`](../../tools/sandrune/sandrune)** — Control-plane CLI exposing `doctor`, `models`, `advise`, `waybar`, `bench`, `prof`, `serve` (with `--moe-k`, `--loop`, `--loop-passes`, `--engram`, `--mmproj`, `--kv-type`, `--profile auto|ac|battery`, `--coopmat`, systemd cgroup limits), and `preload`. *(Planned v1.0 roadmap items not yet in `sandrune`: `pull`, `run`, `convert`, OS governor/wattage capping.)*
- **[`tools/sandrune/sandrune-tui`](../../tools/sandrune/sandrune-tui)** — Pure-stdlib `curses` dashboard inheriting the Omarchy 16-color terminal palette, with `0x6f` status badge, UMA memory bar, `macsmc_hwmon` watts/fans, active `sandrune-*`/`llama*` systemd units, model inventory (`j`/`k` + `a` advise + `d` doctor + `r` refresh), and `--once` headless snapshot mode.
- **[`tools/sandrune/verify_formal.py`](../../tools/sandrune/verify_formal.py)** — 12-part verification & fuzz suite (`Z3` Models `1.1`–`1.8`, explicit-state BFS `VkPipelineCache` model check `2.1`, `SymPy` `3.1`–`3.2`, and `Hypothesis` `4.1` 1,700-case CLI fuzzer).
- **[`tools/sandrune/omarchy/`](../../tools/sandrune/omarchy)** — Drop-in Omarchy desktop files: [`waybar-sandrune.jsonc`](../../tools/sandrune/omarchy/waybar-sandrune.jsonc), [`waybar-sandrune.css`](../../tools/sandrune/omarchy/waybar-sandrune.css), [`hyprland-sandrune.conf`](../../tools/sandrune/omarchy/hyprland-sandrune.conf), and Arch/Omarchy [`PKGBUILD`](../../tools/sandrune/omarchy/PKGBUILD).
- **[`tools/sandrune/recipes/`](../../tools/sandrune/recipes/README.md)** — Declarative 16 GiB Mac TOML recipes: [`16gb-mac-coding-moe.toml`](../../tools/sandrune/recipes/16gb-mac-coding-moe.toml), [`16gb-mac-1bit-27b.toml`](../../tools/sandrune/recipes/16gb-mac-1bit-27b.toml), and [`16gb-mac-longctx-64k.toml`](../../tools/sandrune/recipes/16gb-mac-longctx-64k.toml).

---

## Key Verified Milestones (`v0.5.0` — Apple MacBook Pro 14" M1 Pro `G13S C0`)

- **Backend Op Correctness:** Full all-op `test-backend-ops` PASS (`25,721 / 25,721` across all GGML ops & `30` GGUF dtypes) on stock Mesa 26.3.1 and `0x6f` `HK_ENABLE_COOPMAT=1`, plus `12 / 12` verification/fuzz checks PASS (`8` Z3 models, `55`-state BFS model check, `2` SymPy checks, `1,700` Hypothesis CLI fuzz cases) in [`verify_formal.py`](../../tools/sandrune/verify_formal.py).
- **AGX `0x6f` Matrix Cores (`v0.5` 16-warp `128×128 BK=64` + Row-Major `buf_b_rm` + `COOPMAT_STAGE_ALIAS_BUF_A`, `79`–`89` GPRs / `1,024` threads / `0` spills):** **`2.70 TFLOPS`** `q4_0`, **`2.62 TFLOPS`** `q8_0`, **`2.54 TFLOPS`** `q2_K`, **`2.52 TFLOPS`** `mxfp4`, **`2.50 TFLOPS`** `f16` & `iq4_xs`, **`2.48 TFLOPS`** `q4_K`, **`2.38 TFLOPS`** `q5_K`; MoE `MUL_MAT_ID` `128×64 BK=64` **`1.05 TFLOPS`** `q8_0` / **`846.1 GFLOPS`** `q4_K` (`128×8`, `+24.6%`); real `pp512` **`2.65×`** `Qwen3-4B-Q4_K_M` (`321.1 t/s`), **`2.58×`** `LFM3-Omni-2B-Q4_K_M` (`776.5 t/s`), **`2.55×`** `LFM3-Omni-2B-Q8_0` (`839.1 t/s`), **`2.43×`** `Qwopus3.5-4B` (`274.6 t/s`), **`1.75×`** `LFM2.5-24B-A2B` (`248.9 t/s`), **`1.65×`** `Inkling-2-Mini-UD-Q2_K_XL` (`82.8 t/s`), **`2,947.3 t/s`** `embeddinggemma-2-Q8_0`.
- **Decode Roofline (`v0.5` 8-lane `uvec4` `Q4_K`/`Q5_K` + zero-`i2f` `Q2_K`/`Q3_K`/`Q8_0` + `IQ4_NL` pair-LUT + `RMS_NORM` subgroup reduction):** `Q4_K` **`286.96 us`** (`409.3 GFLOPS` / `115.1 GB/s`, `+51.7%` vs `v0.4`), `Q5_K` **`373.89 us`** (`+67.1%`), `Q3_K` **`514.27 us`** (`+72.7%`), `Q2_K` **`489.70 us`** (`+33.0%`), `Q8_0` **`637.45 us`** (`+18.6%`), `Q6_K` **`510.98 us`** (`+15.8%`), `IQ4_NL` **`332.57 us`** (`99.3 GB/s`), MoE `MUL_MAT_ID` `q4_K` `n=1` **`75.02 us`** (`+48.0%`); real `tg64` `MiniCPM5-15B-A2.5B` **`35.20 t/s`**, `LFM2.5-24B-A2B` **`33.17 t/s`**, `Qwen3-4B` **`29.23 t/s`**, `Qwopus3.5-4B` **`24.87 t/s`**.
- **1-Bit `Q1_0` Zero-`pcw` Bit-Plane Popcount + SB8 (`144 B`):** `89.54 us` (`1.31 TFLOPS`, `B=8`) / `81.75 us` (`1.44 TFLOPS`, `B=4`) matvec; `Bonsai-27B-Q1_0` **`15.78 ± 0.12 t/s`** (stock Mesa) / **`15.94 ± 0.22 t/s`** (`0x6f`) `tg64` and **`41.43 t/s`** `pp512` (`+24.5%` vs `v0.4`).
- **Zero-Bounce UMA & Auto Core Detection:** `0 / 67,117` pages left in Linux page cache (`posix_fadvise(POSIX_FADV_DONTNEED)`), atomic `.tmp.<pid>.<seq>` + `rename()` `$XDG_CACHE_HOME/sandrune/vk_pipeline_cache_*.bin`, and automatic `M1`–`M4 Max` GPU core detection.
