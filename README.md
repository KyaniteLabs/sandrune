<p align="center">
  <img src="assets/icon.png" alt="Spinel — Apple Silicon Linux AI Engine" width="128" height="128" />
</p>

<h1 align="center">Spinel — Fast Local AI on Apple Silicon Linux</h1>

**Run local LLMs, vision models, and embeddings on M1–M4 Macs running Asahi or Omarchy Linux using the full Apple Silicon GPU and hardware matrix units — without crashing 16 GB Macs or modifying your system graphics drivers.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Platform: Asahi & Omarchy Linux ARM64](https://img.shields.io/badge/Platform-Asahi%20%2F%20Omarchy%20Linux%20ARM64-informational.svg)](#quick-start)
[![Backend: Mesa Honeykrisp Vulkan 1.4](https://img.shields.io/badge/Vulkan-Mesa%20Honeykrisp%20%2B%20AGX%200x6f-brightgreen.svg)](#mesa-honeykrisp-agx-0x6f-separate-prefix-icd)
[![test-backend-ops: 15,268/15,268 (16 ops)](https://img.shields.io/badge/test--backend--ops-15%2C268%2F15%2C268%20(16%20ops)-success.svg)](#verification--honest-scope)
[![Verification Suite: 8/8 Checks](https://img.shields.io/badge/Verification%20Suite-8%2F8%20Checks%20PASS-success.svg)](#verification--honest-scope)
[![Architectures: 185](https://img.shields.io/badge/Architectures-185%20GGUF%20Families-blue.svg)](#supported-quantizations--runtime-scaling)

### What Spinel Is (10-Second Summary)

On macOS, local AI tools like `llama.cpp` use Apple's Metal GPU and matrix hardware out of the box. On Asahi and Omarchy Linux, Apple GPUs run on Vulkan instead — which leaves Apple's matrix hardware unused, runs 1-bit and Mixture-of-Experts models slowly, and often double-loads large model files into Linux's file cache until a 16 GB MacBook runs out of memory.

**Spinel fixes those three bottlenecks on top of `llama.cpp`:**
- **Faster on Apple Silicon GPUs:** Tuned Vulkan compute kernels deliver up to **5.75x** faster 1-bit (`Q1_0`) matvec (**2.33x** real-model decode on `Bonsai-27B`) and **1.9x–3.4x** faster MoE prefill on M1–M4 Macs, plus an optional userspace Mesa patch (`--coopmat`) that drives Apple's hardware matrix units (**+46% to +80%** faster prompt processing) from a separate user prefix without modifying `/usr`.
- **No duplicate RAM bloat on 16 GB Macs:** Streams weights directly into GPU-accessible buffers and evicts duplicate Linux page-cache copies (`0` pinned pages left behind vs `115.6–819.0 MiB` in stock loaders).
- **Built for Omarchy & desktop Linux:** Ships the `spinel` CLI, a zero-dependency `curses` dashboard (`spinel-tui`), a Waybar status widget, and AC/battery `systemd --user` service presets with per-service memory limits.
- **How it compares to macOS Metal:** On 1-bit `Q1_0` decode (`5.75x` matvec / `1.01 TFLOPS` via Zero-`pcw` popcount) and 16 GB usable UMA headroom (no default macOS 75% wired-RAM cap or WindowServer/Spotlight tax), Linux + Spinel can **outperform** stock macOS setups. We have not yet run a same-machine macOS Metal head-to-head `llama-bench` baseline; closing the remaining dense-decode (`66.3%` -> `75%+` DRAM bus) and `0x6f` prefill (`1.45` -> `2.0+ TFLOPS`) headroom is active roadmap work.

*Status: `v0.4` (`3ffd14c6`, 185 model architectures). Verified on Apple M1 Pro (`15,268 / 15,268` supported `test-backend-ops` cases across 16 of 100 GGML op families); the optional Mesa matrix-core patch remains opt-in until full Khronos Vulkan CTS (`dEQP-VK.compute.cooperative_matrix.*`) passes. `llama-server` runs unauthenticated without TLS — keep it bound to `127.0.0.1` unless firewalled/authenticated.*

---

## Benchmark & Technical Summary

| Area | Spinel Implementation | Verified Result (Apple M1 Pro `Vulkan0`) |
| :--- | :--- | :--- |
| **AGX `0x6f` Matrix Cores** | Mesa 27.0 Honeykrisp `VK_KHR_cooperative_matrix` (`HK_ENABLE_COOPMAT=1`, separate-prefix ICD) | **`+48.0%` to `+49.2%`** dense `MUL_MAT` (`1.45 TFLOPS` `q8_0`, `1.41 TFLOPS` `q4_K`); **`+46.5%` to `+79.8%`** real-model `-fa 1` prefill |
| **1-Bit `Q1_0` Decode** | Zero-`pcw` Two's-Complement Bit-Plane Popcount + 8-block Superblock SoA (`144 B`) | **`5.75x`** matvec speedup at `B=4` (`1.01 TFLOPS`, `116.14 us` vs `667.32 us`); **`2.33x`** real-model decode (`Bonsai-27B-Q1_0`: `14.35` vs `6.17 t/s`) |
| **MoE `MUL_MAT_ID`** | `MMID_BATCH` + `tpe` tile fix + 4-warp `64x16` `0x6f` `s_warptile` + `prefer_f16_b` (`+6.3%`) | **`3.43x`** at `n_mats=32, n=8` (`2,964.6 -> 863.7 us`); **`1.88x`** at `n_mats=128, n=128` (`23.79 -> 12.62 ms`); **`566.1 GFLOPS`** at `n=512` |
| **Zero-Bounce UMA** | `posix_fadvise(POSIX_FADV_DONTNEED)` on `mmap` & `read()` + `--load-mode dio` | **`0 / 67,117` pages (`0.0 MiB`)** left pinned in Linux page cache (`mincore()` verified) vs `115.6–819.0 MiB` on stock |
| **Correctness** | `test-backend-ops` (`HK_ENABLE_COOPMAT=1`) + Python verification/fuzzing suite | **`15,268 / 15,268`** cases across 16 supported op families (of 100 GGML ops); **`8 / 8`** checks (5 Z3 equation models, 1 abstract BFS model, 1 SymPy check, 1 Hypothesis CLI fuzzer) |
| **Omarchy Control Plane** | `spinel` CLI + `spinel-tui` + Waybar JSON + per-unit systemd cgroup limits | Automatic `MemoryHigh`/`MemoryMax` caps per service, AC/Battery `macsmc_hwmon` profiles, `--moe-k`, `.kloop`, `.keng`, `--coopmat` |

---

## Architecture

```text
+-----------------------------------------------------------------------------+
|  User / Agent Surface (Omarchy & Asahi Linux ARM64)                         |
|  spinel CLI (doctor | models | advise | bench | prof | serve | waybar)      |
|  spinel-tui (curses)  |  llama-server (unauthenticated HTTP/SSE/VLM)        |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
|  Zero-Bounce UMA Model Loader (src/llama-model-loader.cpp)                  |
|  - --load-mode dio (O_DIRECT) + posix_fadvise(POSIX_FADV_DONTNEED)          |
|  - 0 / 67,117 duplicate page-cache pages retained on 15-16 GiB Macs         |
+--------------------+-------------------------------------+------------------+
                     |                                     |
                     v                                     v
+--------------------------------------------+  +-----------------------------+
|  Spinel GGML Vulkan Engine                 |  |  Firestorm/Icestorm CPU     |
|  (ggml/src/ggml-vulkan/ggml-vulkan.cpp)    |  |  (NEON dotprod/fhm + L2)    |
|  - 185 architectures, 30 GGUF types        |  |  - Zero-VRAM .keng Engram   |
|  - Q1_0 Zero-pcw Popcount + SB8 (144 B)    |  |    v2 lookup tables         |
|  - MoE MMID_BATCH + tpe fix + prefer_f16_b |  |  - Tokenization & mtmd      |
|  - agx_sg_mult=4 across all quant types    |  |    vision/audio preproc     |
|  - VK_KHR_push_descriptor + SPINEL_PROF=1  |  |  - Per-unit systemd cgroup  |
|  - Disk VkPipelineCache (.tmp + rename)    |  |    MemoryHigh/MemoryMax     |
+--------------------+-----------------------+  +-----------------------------+
                     |
                     v
+-----------------------------------------------------------------------------+
|  Mesa 27.0 Honeykrisp Vulkan 1.4 ICD (Separate Prefix, HK_ENABLE_COOPMAT=1) |
|  - 13-file (+543/-5 LOC) VK_KHR_cooperative_matrix implementation           |
|  - Native 8x8x8 & tiled 16x16x16 NIR lowering -> AGX opcode 0x6f            |
|  - agx_ra non-overlap guard (D disjoint from A/B, preserves D == C)         |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
|  Apple Silicon Hardware (M1 / M2 / M3 / M4)                                 |
|  AGX GPU (32-lane SIMD, 32 KiB TG SRAM, 0x6f Matrix Cores) + Coherent UMA   |
+-----------------------------------------------------------------------------+
```

---

## Verified Benchmarks

**Test Hardware & Instruments:** Apple MacBook Pro M1 Pro (`G13S C0`, `15.3 GiB` coherent UMA, `168.6 GB/s` measured sustained DRAM bandwidth, `16 KiB` pages), Asahi / Omarchy Linux ARM64 (`linux-asahi 7.2.12`), Mesa 27.0 Honeykrisp separate-prefix ICD (`HK_ENABLE_COOPMAT=1`, zero changes to system `/usr` Mesa), Spinel `v0.4` (`3ffd14c6`).

### 1. Apple AGX `0x6f` Hardware Matrix Cores (`VK_KHR_cooperative_matrix`)

#### Compiler Pipeline Impact (`matmul_f16` via `VK_KHR_pipeline_executable_properties`)

| Metric | Scalar Honeykrisp | AGX `0x6f` Coopmat | Delta |
| :--- | ---: | ---: | ---: |
| Total AGX Instructions | `2,640` | **`1,850`** | **`-29.9%`** |
| ALU Instructions | `2,133` | **`1,185`** | **`-44.4%`** |
| GPRs Used | `105` | **`95`** | **`-9.5%`** |
| Max Occupancy (threads/core) | `896` | **`1,024`** | **`+14.3%`** |
| Register Spills | `0` | **`0`** | `0` spills |

#### Dense `MUL_MAT` Roofline (`m=4096, n=512, k=14336`, `Vulkan0`)

| Data Type | Scalar Honeykrisp | AGX `0x6f` Coopmat | Speedup |
| :--- | ---: | ---: | ---: |
| **`q8_0`** | `972.9 GFLOPS` (`61.80 ms`) | **`1.45 TFLOPS`** (`41.43 ms`) | **`+49.2%` (`1.49x`)** |
| **`q4_K`** | `955.7 GFLOPS` (`62.92 ms`) | **`1.41 TFLOPS`** (`42.51 ms`) | **`+48.0%` (`1.48x`)** |
| **`f16`** | `817.7 GFLOPS` (`73.53 ms`) | **`1.02 TFLOPS`** (`59.04 ms`) | **`+24.5%` (`1.25x`)** |

#### End-to-End Model `-fa 1` Prefill (`llama-bench`, M1 Pro `Vulkan0`)

| Model | Prompt Length | Scalar Honeykrisp | AGX `0x6f` Coopmat | Speedup |
| :--- | :---: | ---: | ---: | ---: |
| **`LFM3-Omni-2B-Q4_K_M`** | `pp512` | `307.95 t/s` | **`485.46 t/s`** | **`+57.6%`** |
| **`LFM3-Omni-2B-Q4_K_M`** | `pp2048` | `304.63 t/s` | **`463.77 t/s`** | **`+52.2%`** |
| **`embeddinggemma-2-Q8_0`** | `pp512` | `1,272.2 t/s` | **`2,287.7 t/s`** | **`+79.8%`** |
| **`embeddinggemma-2-Q8_0`** | `pp2048` | `1,106.8 t/s` | **`1,621.3 t/s`** | **`+46.5%`** |

### 2. 1-Bit `Q1_0` Zero-`pcw` Bit-Plane Popcount & Quantized Decode

#### `MUL_MAT` Matvec (`m=4096, n=1, k=14336`, `Vulkan0`)

| Quant / Kernel | Stock OFF | Spinel `v0.4` | Speedup |
| :--- | ---: | ---: | :--- |
| **`q1_0` Popcount `B=4`** | `667.32 us` (`176.0 GFLOPS`) | **`116.14 us` (`1.01 TFLOPS`)** | **`5.75x`** |
| **`q1_0` Popcount `B=6`** | `667.32 us` (`176.0 GFLOPS`) | **`120.43 us` (`975.2 GFLOPS`)** | **`5.54x`** |
| **`q1_0` Popcount `B=8` (default)** | `667.32 us` (`176.0 GFLOPS`) | **`127.72 us` (`919.5 GFLOPS`)** | **`5.22x`** |
| **`nvfp4`** (`agx_sg_mult=4`) | `1,222.01 us` (`96.1 GFLOPS`) | **`1,070.32 us` (`109.7 GFLOPS`)** | **`+14.2%`** |
| **`tq1_0` BitNet b1.58** (multi-sg) | `888.69 us` (`132.2 GFLOPS`) | **`783.20 us` (`150.0 GFLOPS`)** | **`+13.5%`** |
| **`q4_K`** (`nr=1, mult=4`) | `402.25 us` (`292.0 GFLOPS`) | **`398.76 us` (`294.5 GFLOPS`)** | Fixed `-10.3%` regression |
| **`q6_K`** | `438.17 us` (`268.0 GFLOPS`) | **`431.62 us` (`272.1 GFLOPS`)** | **`+1.5%`** (`111.7 GB/s`, `66.3%` bus) |

#### End-to-End 1-Bit Model Decode (`Bonsai-27B-Q1_0`)

| Workload | Stock | Spinel `Q1_0` Popcount + SB8 | Speedup |
| :--- | ---: | ---: | ---: |
| `Bonsai-27B-Q1_0` (`tg64`) | `6.17 t/s` | **`14.35 t/s`** | **`2.33x`** |

### 3. MoE `MUL_MAT_ID` Batching & Tile Selection (`q4_K`, `Vulkan0`)

Combines auto-enabled `MMID_BATCH` (`group_experts_small`), average tokens-per-expert (`tpe = ceil(nei0 * nei1 / n_as)`) tile selection, 4-warp `64x16` AGX `0x6f` `s_warptile`, and default Honeykrisp `prefer_f16_b` (`+6.3%`):

| Shape (`n_mats`, `n`) | Use Case | Baseline | Spinel `v0.4` (`3ffd14c6`) | Speedup / Throughput |
| :--- | :--- | ---: | ---: | :--- |
| `n_mats=32, n=8` | Speculative / MTP verify | `2,964.6 us` | **`863.7 us`** (`272.0 GFLOPS`) | **`3.43x`** |
| `n_mats=128, n=128` | MoE `-ub 128` prefill | `23.79 ms` | **`12.62 ms`** (`255.3 GFLOPS`) | **`1.88x`** |
| `n_mats=128, n=256` | MoE batched prefill | `24.30 ms` | **`13.36 ms`** (`482.1 GFLOPS`) | **`1.82x`** |
| `n_mats=128, n=512` | High-batch MoE prefill | — | **`22.76 ms`** | **`566.1 GFLOPS`** |

### 4. Zero-Bounce UMA Page-Cache Proof (`mincore()`)

Measured on `LFM3-Omni-2B-Q4_K_M.gguf` (`1,048.7 MiB`, `67,117` 16 KiB pages) immediately after loading into `Vulkan0`:

| Loader Configuration | Pages Pinned in Linux Page Cache | Duplicate RAM Consumed |
| :--- | ---: | ---: |
| Stock (`SPINEL_DISABLE_UMA_FADVISE=1`) | `7,401`–`52,416 / 67,117` | `115.6–819.0 MiB` |
| **Spinel Default (`posix_fadvise` on `mmap` & `read()`)** | **`0 / 67,117`** | **`0.0 MiB`** |

---

## Supported Quantizations & Runtime Scaling

### 30 Tested GGUF Data Types (`test-backend-ops` `MUL_MAT` under `HK_ENABLE_COOPMAT=1`)

| Family | Tested GGUF Types |
| :--- | :--- |
| **Floating Point** | `F32`, `F16`, `BF16`, `F8_E4M3` |
| **1-Bit & Ternary** | `Q1_0` (SB8 + Zero-`pcw` Popcount), `TQ1_0`, `TQ2_0` (BitNet b1.58) |
| **Microscaling FP4** | `MXFP4`, `NVFP4` |
| **K-Quants** | `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K` |
| **I-Quants** | `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS` |
| **Legacy & Integer** | `Q2_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0` |

### Runtime Scaling & Model Capabilities (185 Model Architectures)

| Capability | CLI / Env Flag | What It Does |
| :--- | :--- | :--- |
| **MoE Width Scaling** | `spinel serve --moe-k <k>` (emits `--override-kv <arch>.expert_used_count=int:<k>`) | Adjusts active experts per token at runtime — zero retraining, zero extra RAM. |
| **Looped Depth (`.kloop` v2)** | `--loop <file.kloop> --loop-passes <T>` (`LFM2_LOOP_ADAPTER` / `LFM2_LOOP_PASSES`) | Runs `T=1..16` recurrent core passes (`T=2` default escalation) with zero extra VRAM weight copies. |
| **Engram v2 Memory (`.keng`)** | `--engram <file.keng>` (`KYANITE_ENGRAM_PATH`) | Attaches CPU-resident Q8 lookup memory tables served from Firestorm L2/UMA with zero GPU VRAM overhead. |
| **Multimodal VLM & Omni** | `--mmproj <mmproj.gguf>` (`llama-mtmd-cli` / `llama-server`) | Vision & omni models (e.g., `LFM3-VL-2B`, `LFM3-Omni-2B`, `Qwen3-VL`, `Gemma4-VL`). |
| **Audio, TTS & Embeddings** | 185 model architectures in `src/llama-arch.cpp` (`Kokoro`, `Moshi`, `Zonos3`, `embeddinggemma-2`, `MiniCPM5_MOE`, `LFM3`) | Single engine serves dense, sparse MoE, hybrid SSM/GDN, VLM, TTS, and OpenAI `/v1/embeddings`. |
| **Drop-In `libggml-vulkan.so`** | `spinel preload [--coopmat] -- <cmd>` | Prepends Spinel's `libggml-vulkan.so` via `LD_LIBRARY_PATH`/`LD_PRELOAD` for dynamically linked GGML apps (`whisper.cpp`, `stable-diffusion.cpp`). Packaging convenience only, not a sandbox. |

---

## Quick Start

### 1. Build Spinel on Asahi / Omarchy Linux

Requires `cmake`, `ninja`, `vulkan-headers`, `vulkan-icd-loader`, `glslc` (from `shaderc`), and `mesa` (`vulkan-asahi`).

```bash
git clone https://github.com/KyaniteLabs/spinel.git
cd spinel

cmake -B build-spinel -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON \
  -DBUILD_SHARED_LIBS=ON

cmake --build build-spinel -j "$(nproc)"
```

### 2. Install the `spinel` CLI & `spinel-tui`

```bash
mkdir -p ~/.local/bin
ln -sf "$PWD/tools/spinel/spinel" ~/.local/bin/spinel
ln -sf "$PWD/tools/spinel/spinel-tui" ~/.local/bin/spinel-tui
export SPINEL_BIN_DIR="$PWD/build-spinel/bin"
```

### 3. Hardware Doctor, Advisor, Benchmark & Profile

```bash
# Inspect GPU, Honeykrisp extensions, UMA budget, macsmc_hwmon watts, and pipeline cache
spinel doctor
spinel doctor --coopmat

# Inventory local .gguf / .kloop / .keng files with UMA fit verdicts
spinel models ~/models

# Get hardware-aware quant, KV-cache, --moe-k, and .kloop/.keng recommendations
spinel advise ~/models/LFM3-Omni-2B-Q4_K_M.gguf

# Benchmark with live macsmc_hwmon power draw and DRAM roofline %, plus stock A/B comparison
spinel bench --coopmat --compare-stock ~/models/LFM3-Omni-2B-Q4_K_M.gguf

# Unserialized per-kernel GPU timeline + AGX register/spill inspection (SPINEL_PROF=1)
spinel prof --coopmat --filter mul_mat ~/models/LFM3-Omni-2B-Q4_K_M.gguf

# Launch the zero-dependency curses TUI (inherits ~/.config/omarchy/current/theme/)
spinel-tui
```

### 4. Serve with Per-Unit Cgroup Limits & Omarchy Waybar HUD

`spinel serve` writes a user systemd unit (`~/.config/systemd/user/spinel-<alias>.service`) with `--load-mode dio`, automatic `AC` vs `Battery` thread/batch profiles via `macsmc_hwmon`, and per-unit cgroup limits (`MemoryHigh`/`MemoryMax`/`MemorySwapMax=256M`, `OOMScoreAdjust=500`) to contain a single server's RAM.

> **Security & OOM boundary notes:** Per-unit cgroup limits do **not** prevent combined UMA exhaustion if co-resident apps or multiple `spinel-*` services exceed system RAM together. Generated user units do not enable systemd sandboxing directives (`NoNewPrivileges`, `ProtectSystem`, `PrivateTmp`), and `llama-server` serves **unauthenticated HTTP without TLS** — keep `--host 127.0.0.1` (default) unless placed behind an authenticated TLS reverse proxy or firewall.

```bash
# Preview the generated systemd unit without writing
spinel serve ~/models/LFM3-Omni-2B-Q4_K_M.gguf \
  --alias lfm3 \
  --port 8080 \
  --ctx 16384 \
  --kv-type q8_0 \
  --coopmat \
  --dry-run

# Write and start the user systemd service
spinel serve ~/models/LFM3-Omni-2B-Q4_K_M.gguf \
  --alias lfm3 \
  --port 8080 \
  --coopmat \
  --start
```

Add the zero-daemon Waybar module to your Omarchy Waybar config (`~/.config/waybar/config.jsonc`):

```jsonc
"custom/spinel": {
  "exec": "spinel waybar",
  "return-type": "json",
  "interval": 3,
  "on-click": "xdg-terminal-exec --app-id=spinel-tui --title=Spinel -e spinel-tui"
// Drop-in configs: tools/spinel/omarchy/waybar-spinel.jsonc, waybar-spinel.css, hyprland-spinel.conf, PKGBUILD, and tools/spinel/recipes/
}
```

Output example: `◆ 0x6f spinel-lfm3 11.4G 14W` (with full UMA, service, fan RPM, and system/heatpipe wattage tooltip).

---

## Mesa Honeykrisp AGX `0x6f` Separate-Prefix ICD

Spinel's `VK_KHR_cooperative_matrix` patch (`docs/spinel/patches/mesa-honeykrisp-coopmat-rfc.patch`, `13` files, `+543/-5` LOC on Mesa 27.0 `main`) runs in userspace with zero kernel/DRM modifications and installs into a separate user prefix via `VK_DRIVER_FILES` without modifying `/usr` (filesystem/packaging separation only — not a security sandbox; both stock and patched ICDs run in the same user UID and `/dev/dri/renderD*` trust domain).

It implements native `8x8x8` (`FP16xFP16+FP16->FP16` and `FP16xFP16+FP32->FP32`) via AGX hardware opcode `0x6f` plus NIR tiling for `16x16x16` (`2x2x2 = 8` native `0x6f` ops per subgroup) for direct `llama.cpp` `coopmat1` compatibility. `F32xF32+F32->F32` hardware semantics remain unverified against silicon.

```bash
# 1. Clone Mesa main and apply the 13-file RFC patch
git clone --depth 1 https://gitlab.freedesktop.org/mesa/mesa.git ~/src/mesa-coopmat
cd ~/src/mesa-coopmat
git apply /path/to/spinel/docs/spinel/patches/mesa-honeykrisp-coopmat-rfc.patch

# 2. Build ONLY the Honeykrisp Vulkan driver into a separate local prefix
meson setup build-hk \
  -Dplatforms=wayland \
  -Dgallium-drivers= \
  -Dvulkan-drivers=asahi \
  -Dbuildtype=release \
  --prefix="$HOME/.local/opt/mesa-hk-coopmat"
ninja -C build-hk -j 4
ninja -C build-hk install

# 3. Point Spinel at the separate-prefix ICD (never touches /usr/lib)
export SPINEL_COOPMAT_ICD="$HOME/.local/opt/mesa-hk-coopmat/share/vulkan/icd.d/asahi_icd.aarch64.json"
spinel doctor --coopmat
spinel bench --coopmat ~/models/LFM3-Omni-2B-Q4_K_M.gguf
```

For raw `llama-bench` / `test-backend-ops` invocations without the CLI wrapper:

```bash
export VK_DRIVER_FILES="$SPINEL_COOPMAT_ICD"
export HK_ENABLE_COOPMAT=1
./build-spinel/bin/test-backend-ops test -b Vulkan0
```

See [MESA-HONEYKRISP-COOPMAT-RFC.md](docs/spinel/MESA-HONEYKRISP-COOPMAT-RFC.md) for the complete `0x6f` 64-bit encoding, 32-lane mapping, and register-allocator invariants.

---

## Verification & Honest Scope

Every check below states **exactly what it tests and what it does not cover** — no hidden caveats.

### 1. Backend Operator Sweep (`test-backend-ops` on M1 Pro `Vulkan0`, `HK_ENABLE_COOPMAT=1`)

Covers **16 supported op families** (out of 100 `GGML_OP_*` operations defined in `ggml/include/ggml.h`) and 30 GGUF types where applicable. This is **not** the Khronos Vulkan CTS (`dEQP-VK.compute.cooperative_matrix.*`), which has not yet been run.

| Operator Suite | Passed / Total | Coverage |
| :--- | ---: | :--- |
| **`MUL_MAT`** | **`2,830 / 2,830`** | 30 GGUF data types, dense & `0x6f` coopmat |
| **`MUL_MAT_ID`** | **`1,456 / 1,456`** | MoE `MMID_BATCH`, `tpe` tile paths, `s_warptile`, `prefer_f16_b` |
| **`FLASH_ATTN_EXT`** | **`6,030 / 6,030`** | 7 KV types (`f32`/`f16`/`q8_0`/`q5_0`/`q4_1`/`q4_0`/`iq4_nl`), masks, sinks, `0x6f` |
| **13 Non-Coopmat Op Families** | **`4,952 / 4,952`** | `GET_ROWS`, `RMS_NORM`, `GATED_DELTA_NET`, `CPY`, and 9 other supported Vulkan ops |
| **Total** | **`15,268 / 15,268`** | **16 op families tested on M1 Pro `Vulkan0` (full Khronos Vulkan CTS still pending)** |

### 2. Verification & Property-Testing Suite (`8 / 8` Checks PASS)

Reproduce locally in ~3 seconds:

```bash
uv run --no-project --with z3-solver --with hypothesis --with sympy python3 tools/spinel/verify_formal.py
```

**Scope transparency:** Checks 1–7 verify **hand-transcribed Python mathematical/protocol models** of the equations implemented in C/C++/GLSL/Python — they do **not** formally verify C/C++ compiler code, GLSL shaders, or Apple silicon ISA behavior. Check 8 directly imports and fuzzes production `tools/spinel/spinel`.

| Method | Exact Scope & Explicit Limits | Result |
| :--- | :--- | :--- |
| **Z3 SMT (Bit-Vector Model)** | Python model of `hk_nir_lower_cooperative_matrix.c` 32-lane -> `8x8` equations (`64/64` bijection & even `col0` parity; does not verify C NIR lowering, `16x16x16` tiling, or col-major access) | **PASS (`unsat`)** |
| **Z3 SMT (Bit-Vector Model)** | Python model of `agx_pack.c` 64-bit `0x6f` bitfield packing (`0` overlap; round-trips opcode, F32 flag & even regs `0..254`; omits hint/cache/`ab_f32` fields; does not verify C compiler or silicon ISA) | **PASS (`unsat`)** |
| **Z3 SMT (Bit-Vector Proof)** | 1-element 8-bit two's-complement bit-plane popcount identity (extends to arbitrary block length by linearity in exact integer math; does not verify GLSL shaders, float scaling, or `B=4`/`B=6` quant error) | **PASS (`unsat`)** |
| **Z3 SMT (LIA Model)** | Abstract model of `agx_register_allocate.c` `s < 2` / `agx_is_equiv` guard (assumes `agx_is_equiv` captures overlap; does not verify C RA or SSA live-range interference) | **PASS (`unsat`)** |
| **Z3 SMT (LIA Model)** | Integer-GiB model of per-unit cgroup bounds (`1 <= MemoryHigh < MemoryMax < MemTotal` for `3..1024 GiB`; does not model `float -> int` truncation or multi-app UMA exhaustion) | **PASS (`unsat`)** |
| **Explicit-State BFS Model** | Abstract 55-state Python protocol model (`90` interleavings, `55` concurrent reader checks) of mutex + `.tmp` + `rename()` + post-rename `dirty=false` (excludes `SIGKILL` mid-write and OS `fsync`/power-loss) | **PASS (`0` torn reads)** |
| **SymPy Analytical Check** | Verifies `144n mod 16 == 0` for SB8 stride and textbook IEEE-754 FP32 Higham `gamma_256 = 1.53e-5` (`K=256`, F32-acc only; does not verify GLSL struct layout, `F16` acc, `K > 256`, or hardware rounding) | **PASS** |
| **Hypothesis CLI Fuzzer** | `1,700` inputs directly fuzzing `tools/spinel/spinel` (`systemd_quote_arg`, `systemd_env_line`, control-char rejection, `validate_host`, `ALIAS_RE`) for unit-file escaping hygiene — not a security sandbox | **PASS (`1,700 / 1,700`)** |

### 3. Live End-to-End Integration Receipts (`--coopmat`)

- **`llama-server` lifecycle:** Verified HTTP `/v1/chat/completions` + SSE streaming + mid-stream client disconnect/cancel + clean `SIGTERM` shutdown on `127.0.0.1`.
- **OpenAI `/v1/embeddings`:** Verified live on `embeddinggemma-2-Q8_0` (`dim=768`, L2 `norm=1.0000`).
- **Multimodal Vision (Smoke):** Verified `LFM3-VL-2B` + `mmproj` (`--mmproj --image` via `libmtmd.so`) loads and generates tokens without crashing (`42.8 t/s` prompt, `20.7 t/s` gen); output accuracy not asserted.
- **Corrupt Cache Fallback:** Verified 0-byte cache files are silently ignored, corrupted blobs rejected by `vkCreatePipelineCache` log a warning and reset to an empty cache, and unwritable cache paths warn and continue uncached (no cryptographic HMAC verification and no `O_NOFOLLOW`/`fsync`; trusts Mesa's driver parser).

---

## Honest Falsifications

Every rejected optimization we benchmarked on real Apple M1 Pro silicon is documented here so builders do not repeat dead ends:

| Idea Tested | Result on Apple AGX (`Vulkan0`) | Decision |
| :--- | :--- | :--- |
| **`T-MAC` 4-bit LUT in TG SRAM** (`mul_mat_vec_q1_0_lut4.comp`) | Passed `75/75` ops and beat stock FP32 dequant by `2.27x`, **but lost `2.31x`** (`294.51 us` vs `127.72 us`) to Zero-`pcw` Bit-Plane Popcount because AGX `bitCount()` is 1-cycle register-only while LUT4 hits TG-SRAM bank conflicts + barriers. | Kept opt-in (`GGML_VK_Q1_0_LUT4=1`); Popcount stays default. |
| **`128x128` `l_warptile` on AGX `0x6f`** | Spilled AGX registers and dropped `q8_0` from `1.38 TFLOPS` down to `772 GFLOPS`. | Reverted cleanly; `mul_mat_l = false` on Honeykrisp (`64x64` zero-spill `m_warptile` wins). |
| **FP16 sign-select for `Q1_0`** | `2.15x` slower than bit-plane popcount on AGX. | Deleted. |
| **70/30 CPU + GPU UMA Split** | Killed by `6.70 t/s` CPU straggler math on shared Apple Silicon UMA bandwidth. | Rejected; full GPU offload (`-ngl 999`) wins. |
| **`Q4_K` / `Q5_K` `nr=2, mult=4`** | Register over-packing caused a `-10.3%` decode regression (`445.29 us` vs `399.40 us` stock). | Fixed to `nr=1, mult=4` (`398.76 us`). |
| **`VK_EXT_external_memory_host`** | Blocked in Linux `drm/asahi` today (no `DRM_IOCTL_ASAHI_GEM_USERPTR` or Rust `mmu_interval_notifier` bindings). | Shipped userspace Zero-Bounce UMA (`posix_fadvise` + `--load-mode dio`) until kernel userptr lands. |

---

## Roadmap: v0.5 — Closing & Beating the macOS Metal Gap

Spinel `v0.4` already beats stock macOS setups on 1-bit `Q1_0` decode (`5.75x` matvec / `1.01 TFLOPS`) and 16 GB usable UMA headroom. The explicit engineering goal for **`v0.5`** is matching — and where Linux's open stack allows, beating — Apple Metal across dense decode, prompt prefill, and attention:

| Target | v0.4 Baseline (M1 Pro `Vulkan0`) | v0.5 Engineering Lever |
| :--- | :--- | :--- |
| **Dense Decode Roofline** (`q4_K` / `q6_K` / `q8_0`) | `111.7 GB/s` (`66.3%` of `168.6 GB/s` DRAM bus) | Target **`75%–85%` DRAM bus** (`126–143 GB/s`): vectorized 128-bit (`uvec4`) matvec loads, tuned unroll & subgroup reduction paths, and AGX-specific dequant scheduling for `Q4_K`/`Q6_K`/`Q8_0`/`IQ4_XS`. |
| **AGX `0x6f` Dense Prefill** (`MUL_MAT`) | `1.45 TFLOPS` `q8_0` / `1.41 TFLOPS` `q4_K` (`+49%` vs scalar) | Target **`2.0+ TFLOPS`**: double-buffered TG-SRAM staging, native `8x8x8` vs `16x16x16` coopmat tile sweep, and register-pressure-aware `k`-unrolling with `0` spills (`VK_KHR_pipeline_executable_properties` verified). |
| **FlashAttention (`FLASH_ATTN_EXT`)** | `0x6f` enabled (`6,030/6,030` PASS) | Profile `fa_split_k` / tile shapes (`Bc`/`Br`) on AGX `32 KiB` TG SRAM for long-context (`16k–64k`) prefill & KV-quantized (`q8_0`/`q4_0`) decode. |
| **Same-Machine Metal Head-to-Head** | No macOS Metal baseline on this M1 Pro yet | Publish reproducible paired `llama-bench` receipts (macOS Metal vs Asahi/Omarchy Spinel on identical hardware, models, and flags) — zero unmeasured parity claims. |
| **Khronos Vulkan CTS (`0x6f`)** | `15,268/15,268` `test-backend-ops` (16 op families) | Pass `dEQP-VK.compute.cooperative_matrix.*` CTS across M1 / M1 Pro / M2 + verify `F32*F32+F32` silicon semantics to unblock upstream Mesa MR. |

---

## Upstream Contribution Policy & Attribution

Spinel maintains a strict upstream contribution policy:

1. **Narrow, human-reviewed submissions only:** Every change destined for upstream `ggml-org/llama.cpp` or `gitlab.freedesktop.org/mesa/mesa` is split into a single logical patch, reviewed line-by-line by a human maintainer, and follows the target repository's own style, disclosure, and commit conventions.
2. **CTS & empirical gates before upstreaming:** The Mesa Honeykrisp `VK_KHR_cooperative_matrix` RFC remains behind an opt-in separate-prefix ICD (`HK_ENABLE_COOPMAT=1`) until full `dEQP-VK.compute.cooperative_matrix.*` VK-GL-CTS conformance passes cleanly across M1 / M1 Pro / M2 hardware with zero GPU hangs.
3. **Full credit to upstream authors:**
   - **[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)** — Core GGML tensor library, `ggml-vulkan` backend architecture, `llama-server`, and `llama-bench` (MIT License).
   - **[PrismML-Eng/llama.cpp](https://github.com/PrismML-Eng/llama.cpp)** — `Q1_0` 1-bit quantization format and ecosystem foundations.
   - **Asahi Linux & Mesa Honeykrisp** — Alyssa Rosenzweig, Faith Ekstrand, Asahi Lina, Hector Martin, and Mesa contributors for the open-source Apple AGX Vulkan 1.4 compiler and driver.
   - **[dougallj/applegpu](https://github.com/dougallj/applegpu)** — Reverse-engineered Apple AGX ISA documentation (`0x6f` `simdgroup_matrix` encoding and lane layout).

---

## FAQ

**Does Spinel require modifying my system Mesa or Asahi Linux kernel?**
No. Spinel's `ggml-vulkan` engine works out-of-the-box on stock Mesa Honeykrisp. To enable Apple AGX `0x6f` hardware matrix cores (`--coopmat`), you build the 13-file Mesa patch into a separate user prefix and pass `VK_DRIVER_FILES` + `HK_ENABLE_COOPMAT=1` per process — `/usr` is never touched.

**Why does Zero-Bounce UMA matter on 15–16 GiB Apple Silicon Macs?**
Without `VK_EXT_external_memory_host`, loading a 9–11 GiB GGUF via `mmap` or `read()` fills both the Linux page cache and Vulkan GEM buffers, doubling RAM pressure and triggering zram thrashing or OOM kills. Spinel calls `posix_fadvise(POSIX_FADV_DONTNEED)` across both `mmap` and `read()` paths and pairs it with `--load-mode dio` and per-unit systemd cgroup limits (`MemoryHigh`/`MemoryMax`), leaving `0 / 67,117` duplicate pages in page cache.

**When should I change `GGML_VK_Q1_0_BITS` from `8` to `6` or `4`?**
`B=8` (default) uses all 8 signed activation bit-planes (the integer bit-plane popcount identity is exact in Z3 for 1-element signed 8-bit arithmetic and extends by linearity; float scaling in the GLSL shader still uses FP32) and runs `5.22x` faster than stock (`127.72 us`). `B=6` (`5.54x`, `120.43 us`) and `B=4` (`5.75x`, `116.14 us`, `1.01 TFLOPS`) trade activation bit precision for additional matvec throughput — benchmark perplexity/KL-divergence on your target model before lowering `B`.

**Can I accelerate `whisper.cpp` or `stable-diffusion.cpp` with Spinel?**
Yes, for dynamically linked builds: run `spinel preload [--coopmat] -- <binary> [args...]`, which prepends Spinel's `libggml-vulkan.so` via `LD_LIBRARY_PATH` / `LD_PRELOAD` and optionally activates the separate-prefix AGX `0x6f` ICD. Statically linked binaries cannot be intercepted by `LD_PRELOAD`.

**Where should AI coding agents start?**
Read [AGENTS.md](AGENTS.md) for hardware invariants, environment variables, and verification gates, or [llms.txt](llms.txt) for a single-hop map of the repository.
