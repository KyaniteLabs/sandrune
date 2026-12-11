# Sandrune Engineering Docs Hub — Apple Silicon Linux AI Inference (Asahi / Omarchy / Mesa Honeykrisp)

Canonical documentation, driver RFC patches, formal verification proofs, CLI/TUI control plane, and Omarchy desktop integration for **Sandrune** (`v0.5.0`) on Apple Silicon (`M1`–`M4`) Linux.

> **Agent-First Manifest:** See [`docs/sandrune/llms.txt`](llms.txt) for an `llmstxt.org`-formatted index of every Sandrune document, patch, script, and recipe.

---

## Quick-Lookup Table (Questions → Exact Files & Commands)

| Question | Exact File(s) | Exact Command / Env |
| :--- | :--- | :--- |
| **How do I enable AGX `0x6f` matrix cores?** | [`MESA-HONEYKRISP-COOPMAT-RFC.md`](MESA-HONEYKRISP-COOPMAT-RFC.md), [`mesa-honeykrisp-coopmat-rfc.patch`](patches/mesa-honeykrisp-coopmat-rfc.patch) | `HK_ENABLE_COOPMAT=1` + `VK_DRIVER_FILES=~/src/sandrune_asahi_icd.json`, or `sandrune bench --coopmat <model>` / `sandrune serve --coopmat ...` |
| **Where are the Z3, Model-Check, SymPy & Hypothesis proofs?** | [`tools/sandrune/verify_formal.py`](../../tools/sandrune/verify_formal.py) | `uv run --with z3-solver --with hypothesis --with sympy python3 tools/sandrune/verify_formal.py` |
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
- **[`tools/sandrune/verify_formal.py`](../../tools/sandrune/verify_formal.py)** — 8-part verification & fuzz suite (`Z3` Theorems `1.1`–`1.5`, explicit-state BFS `VkPipelineCache` model check `2.1`, `SymPy` `3.1` SB8/Higham bounds, and `Hypothesis` `4.1` 1,700-case CLI fuzzer).
- **[`tools/sandrune/omarchy/`](../../tools/sandrune/omarchy)** — Drop-in Omarchy desktop files: [`waybar-sandrune.jsonc`](../../tools/sandrune/omarchy/waybar-sandrune.jsonc), [`waybar-sandrune.css`](../../tools/sandrune/omarchy/waybar-sandrune.css), [`hyprland-sandrune.conf`](../../tools/sandrune/omarchy/hyprland-sandrune.conf), and Arch/Omarchy [`PKGBUILD`](../../tools/sandrune/omarchy/PKGBUILD).
- **[`tools/sandrune/recipes/`](../../tools/sandrune/recipes/README.md)** — Declarative 16 GiB Mac TOML recipes: [`16gb-mac-coding-moe.toml`](../../tools/sandrune/recipes/16gb-mac-coding-moe.toml), [`16gb-mac-1bit-27b.toml`](../../tools/sandrune/recipes/16gb-mac-1bit-27b.toml), and [`16gb-mac-longctx-64k.toml`](../../tools/sandrune/recipes/16gb-mac-longctx-64k.toml).

---

## Key Verified Milestones (`v0.5.0` — Apple MacBook Pro 14" M1 Pro `G13S C0`)

- **Backend Op Correctness & Real WikiText-2 KLD:** `8,404 / 8,404` `v0.5` `MUL_MAT` + `MUL_MAT_ID` PASS across stock Mesa and `0x6f` `128×128` 16-warp + `15,268 / 15,268` across `16` ops and `30` GGUF dtypes; real WikiText-2 (`16` chunks, `LFM3-Omni-2B-Q4_K_M`) verifies `Max KLD = 0.000001` (`100.000%` same top-p) on stock Mesa `v0.5` and `Mean KLD = 0.002923` (`96.471%` same top-p) on `0x6f` `128×128`.
- **Verification & Fuzz Suite:** `8 / 8` checks PASS (5 Z3 equation models, 1 abstract BFS model, 1 SymPy check, 1,700-case Hypothesis CLI fuzzer) in [`verify_formal.py`](../../tools/sandrune/verify_formal.py).
- **AGX `0x6f` Matrix Cores (`v0.5` 16-warp `128×128` + hoisted `cache_b`, `-r 3`):** **`2.54 TFLOPS`** `q8_0` (`+75.2%` vs `v0.4`), **`2.39 TFLOPS`** `q4_K` (`+69.5%` vs `v0.4`), `95`–`99` GPRs / `1,024` threads / `0` spills; real `pp512` **`2.45×`** `LFM3-Omni-2B-Q8_0` (`818.8 t/s`), **`2.40×`** `Qwen3-4B-Q4_K_M` (`315.4 t/s`), **`2.32×`** `LFM3-Omni-2B-Q4_K_M` (`768.0 t/s`), **`2.05×`** `embeddinggemma-2-Q8_0` (`2,957.3 t/s`).
- **K-Quant Decode & MoE `MUL_MAT_ID` (`v0.5` unhoisted `nr=2` + `128×64` 8-warp):** `Q4_K` **`+18.9%`** (`83` GPRs), `Q6_K` **`+15.7%`** (`87` GPRs), `Q3_K` **`+14.7%`** (`91` GPRs), `Q5_K` **`+11.2%`** (`95` GPRs), MoE `n=1` decode **`+16.4%`** (`95.35 us`), MoE `n=512` prefill **`+20.0%`** (**`679.2 GFLOPS`**).
- **1-Bit `Q1_0` Zero-`pcw` Bit-Plane Popcount + SB8 (`144 B`):** `89.54 us` (`1.31 TFLOPS`, `B=8`) / `81.75 us` (`1.44 TFLOPS`, `B=4`) matvec; `111`-GPR / `896`-thread `mul_mm_q1_0_pc` (`2.13 TFLOPS` at `n=512`); `Bonsai-27B-Q1_0` **`15.53 ± 0.03 t/s`** `tg64` (`2.58×` vs upstream `03ab4fa`), **`33.50 t/s`** `pp16` (`5.93×`), **`50.52 t/s`** `pp512` (`2.02×`), **100% bit-identical 64-token greedy parity**.
- **Zero-Bounce UMA & Auto Core Detection:** `0 / 67,117` pages left in Linux page cache (`posix_fadvise(POSIX_FADV_DONTNEED)`), atomic `.tmp.<pid>` + `rename()` `$XDG_CACHE_HOME/sandrune/vk_pipeline_cache_*.bin`, and automatic `M1`–`M2 Ultra` GPU core detection.
